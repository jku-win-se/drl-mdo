package learnapi;

import at.ac.tuwien.big.momot.examples.stack.stack.Stack;
import at.ac.tuwien.big.momot.examples.stack.stack.StackFactory;
import at.ac.tuwien.big.momot.examples.stack.stack.StackModel;
import at.ac.tuwien.big.momot.examples.stack.stack.StackPackage;

import java.io.File;
import java.io.IOException;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.stream.Stream;

import org.apache.commons.cli.CommandLine;
import org.apache.commons.cli.DefaultParser;
import org.apache.commons.cli.Options;
import org.apache.commons.cli.ParseException;
import org.eclipse.emf.common.util.TreeIterator;
import org.eclipse.emf.common.util.URI;
import org.eclipse.emf.ecore.EAttribute;
import org.eclipse.emf.ecore.EObject;
import org.eclipse.emf.ecore.EReference;
import org.eclipse.emf.ecore.resource.Resource;
import org.eclipse.emf.ecore.resource.ResourceSet;
import org.eclipse.emf.ecore.resource.impl.ResourceSetImpl;
import org.eclipse.emf.ecore.xmi.XMLResource;
import org.eclipse.emf.ecore.xmi.impl.XMIResourceFactoryImpl;
import org.json.JSONArray;
import org.json.JSONObject;

import SprintPlanning.Backlog;
import SprintPlanning.Plan;
import SprintPlanning.SprintPlanningFactory;
import SprintPlanning.SprintPlanningPackage;
import SprintPlanning.Stakeholder;
import SprintPlanning.WorkItem;
import icmt.tool.momot.demo.architecture.ArchitectureFactory;
import icmt.tool.momot.demo.architecture.ArchitecturePackage;
import icmt.tool.momot.demo.architecture.Attribute;
import icmt.tool.momot.demo.architecture.ClassModel;
import icmt.tool.momot.demo.architecture.Feature;
import icmt.tool.momot.demo.architecture.Method;

/**
 * Generates a dataset of case-study models from their metamodels.
 *
 * The same arguments give the same dataset. Sizes are log-uniform, stratified for validation and test.
 * Each other property is drawn per model uniformly from a fixed range, independent of the size. The
 * ranges, the size range unless --sizes is given, and the SP stakeholder counts run from 0.95 x the
 * smallest to 1.05 x the largest value measured on the benchmark models in --benchmarks, so every
 * benchmark lies inside them; whole numbers are rounded outward (down at the low end, up at the high
 * end), so 10 stacks give at least 9 to 11. The drawn values are not checked on the generated model, so
 * the measured values of small models scatter around them. The properties (see measure()):
 * - CRA: attribute share, data density (chance that a method uses a given attribute) and call density
 * (chance that a method calls a given other method).
 * - SLB: mean load; loads are drawn uniformly from max(0, 2 x mean - 99) to min(99, 2 x mean), 99 being
 * the largest load in the benchmarks.
 * - SP: minimum and maximum sprints per item, the number of stakeholders, and the spread of their item
 * shares (standard deviation of the log shares); Effort and Importance take the values the benchmarks
 * use, uniformly.
 * Duplicates and copies of excluded models are rejected by a content hash.
 *
 * Output: train-N/ for each --train size (smaller sets are symlinks into the largest, so they are
 * contained in larger ones), val/, test/, manifest.csv with each model's drawn properties, and
 * ranges.json with the ranges and the benchmarks' measured properties. Models are named order-nSIZE.xmi.
 *
 * --match BENCHMARK draws models that resemble one benchmark instead: sizes within --size-band (default
 * 0.05) of its size, and each property above within --band (default 0.05) of the value measured on it,
 * both as drawn and as measured on the generated model (models outside are redrawn). SP keeps the
 * benchmark's stakeholders, each with its share of the items within the band, and its values. A
 * property that counts whole things per model (attributes, dependencies, total load, sprints, items per
 * stakeholder; see bases()) is checked as that count, with the band's bounds rounded outward like the
 * sizes: 18 features give sizes 17 to 19, and a stakeholder with 2 of 119 items gets 1 to 3 items.
 */
public class ModelGenerator {

   private static final int MAX_ATTEMPTS = 100;
   // --match also redraws models whose measured properties leave the band; small models need more draws.
   private static final int MAX_MATCHED_ATTEMPTS = 10_000;
   // Without --match, each range runs from (1 - BAND) x the smallest to (1 + BAND) x the largest
   // benchmark value; BAND is also the default of --band and --size-band.
   private static final double BAND = 0.05;
   private static final int SLB_MAX_LOAD = 99;
   // Measured properties that are not drawn from a range.
   private static final Set<String> NOT_RANGED = Set.of("size", "stakeholders");

   private final String caseId;
   private final Random random;
   private final Set<String> seen = new HashSet<>();
   private final List<String> manifest = new ArrayList<>();
   // Property -> {min, max}, drawn uniformly per model, in key order; with --match also checked on the
   // measured model. Sizes {min, max}; SP: stakeholder counts {min, max} and the values items take.
   private final Map<String, double[]> ranges = new TreeMap<>();
   private int[] sizes;
   private int[] stakeholders;
   private JSONArray values;
   // The benchmarks' measured properties, by file name.
   private final JSONObject benchmarks = new JSONObject();
   // With --match: the benchmark's measured properties, the relative band, and its stakeholder shares (SP).
   private JSONObject target;
   private double band;
   private JSONArray targetShares;

   private ModelGenerator(final String caseId, final long seed) {
      this.caseId = caseId;
      this.random = new Random(seed);
   }

   public static void main(final String[] args) throws IOException, ParseException {
      final Options options = new Options();
      options.addOption(null, "case", true, "cra, slb or scrum");
      options.addOption(null, "sizes", true,
            "Size range MIN-MAX (features, stacks or work items); default: from the benchmarks (see the class comment)");
      options.addOption(null, "benchmarks", true, "Folder of the case's benchmark models, which set the ranges");
      options.addOption(null, "train", true, "Comma-separated training-set sizes, e.g. 20,40,80");
      options.addOption(null, "val", true, "Number of validation models");
      options.addOption(null, "test", true, "Number of test models");
      options.addOption(null, "seed", true, "Generator seed");
      options.addOption(null, "exclude", true, "Folder of models the dataset must not contain; repeatable");
      options.addOption(null, "out", true, "Output folder");
      options.addOption(null, "match", true, "Benchmark model the generated models resemble (see the class comment)");
      options.addOption(null, "band", true, "With --match: relative band around each measured property (default " + BAND + ")");
      options.addOption(null, "size-band", true, "With --match: relative band around the size (default " + BAND + ")");
      final CommandLine cmd = new DefaultParser().parse(options, args);

      final ModelGenerator generator = new ModelGenerator(cmd.getOptionValue("case"),
            Long.parseLong(cmd.getOptionValue("seed")));
      if(cmd.hasOption("match")) {
         generator.match(new File(cmd.getOptionValue("match")),
               Double.parseDouble(cmd.getOptionValue("band", Double.toString(BAND))),
               Double.parseDouble(cmd.getOptionValue("size-band", Double.toString(BAND))));
      } else if(cmd.hasOption("benchmarks")) {
         generator.fitRanges(new File(cmd.getOptionValue("benchmarks")));
      } else {
         throw new IllegalArgumentException("--benchmarks or --match is required");
      }
      if(cmd.hasOption("sizes")) {
         final String[] range = cmd.getOptionValue("sizes").split("-");
         generator.sizes = new int[] { Integer.parseInt(range[0]), Integer.parseInt(range[range.length - 1]) };
      }
      final int minSize = generator.sizes[0];
      final int maxSize = generator.sizes[1];
      System.out.println("Sizes " + minSize + "-" + maxSize + ", ranges " + generator.describeRanges().get("ranges"));
      final int[] trainSizes = Arrays.stream(cmd.getOptionValue("train").split(",")).mapToInt(Integer::parseInt)
            .sorted().toArray();
      final int largest = trainSizes[trainSizes.length - 1];
      if(cmd.hasOption("exclude")) {
         for(final String folder : cmd.getOptionValues("exclude")) {
            generator.exclude(new File(folder));
         }
      }

      final Path out = Path.of(cmd.getOptionValue("out"));
      final Path temporary = Path.of(out + ".tmp");
      deleteRecursively(temporary);
      Files.createDirectories(temporary);

      final String largestFolder = "train-" + largest;
      generator.generateSplit("train", temporary.resolve(largestFolder), largestFolder, largest, minSize, maxSize,
            false);
      generator.generateSplit("val", temporary.resolve("val"), "val", Integer.parseInt(cmd.getOptionValue("val", "0")),
            minSize, maxSize, false);
      generator.generateSplit("test", temporary.resolve("test"), "test",
            Integer.parseInt(cmd.getOptionValue("test", "0")), minSize, maxSize, false);

      // File names sort in generation order, so the first n are contained in any larger set.
      final File[] order = temporary.resolve(largestFolder).toFile().listFiles();
      Arrays.sort(order);
      for(final int size : trainSizes) {
         if(size == largest) {
            continue;
         }
         final Path folder = temporary.resolve("train-" + size);
         Files.createDirectories(folder);
         for(int i = 0; i < size; i++) {
            Files.createSymbolicLink(folder.resolve(order[i].getName()),
                  Path.of("..", largestFolder, order[i].getName()));
         }
      }

      try(PrintWriter writer = new PrintWriter(temporary.resolve("manifest.csv").toFile(), StandardCharsets.UTF_8)) {
         writer.println("id,split,size,seed,properties,hash");
         generator.manifest.forEach(writer::println);
      }
      Files.writeString(temporary.resolve("ranges.json"), generator.describeRanges().toString(2) + "\n");

      Files.createDirectories(out.getParent());
      Files.move(temporary, out, StandardCopyOption.ATOMIC_MOVE);
      System.out.println("Generated " + generator.manifest.size() + " models in " + out);
   }

   private static void deleteRecursively(final Path path) throws IOException {
      if(!Files.exists(path)) {
         return;
      }
      try(Stream<Path> paths = Files.walk(path)) {
         paths.sorted(Comparator.reverseOrder()).forEach(p -> p.toFile().delete());
      }
   }

   private void exclude(final File folder) {
      final File[] files = folder.listFiles((dir, name) -> name.endsWith(".xmi"));
      if(files == null) {
         throw new IllegalArgumentException("Cannot read excluded models in " + folder);
      }
      for(final File file : files) {
         seen.add(canonicalHash(newResourceSet().getResource(URI.createFileURI(file.getAbsolutePath()), true)));
      }
   }

   private static EObject load(final File file) {
      return newResourceSet().getResource(URI.createFileURI(file.getAbsolutePath()), true).getContents().get(0);
   }

   /** Ranges from (1 - BAND) x the smallest to (1 + BAND) x the largest value on the benchmarks. */
   private void fitRanges(final File folder) {
      final File[] files = folder.listFiles((dir, name) -> name.endsWith(".xmi"));
      if(files == null || files.length == 0) {
         throw new IllegalArgumentException("No benchmark models in " + folder);
      }
      Arrays.sort(files);
      final Map<String, double[]> extremes = new TreeMap<>();
      final Set<Integer> allValues = new TreeSet<>();
      for(final File file : files) {
         final JSONObject measured = measure(load(file));
         benchmarks.put(file.getName(), measured);
         for(final String key : measured.keySet()) {
            if(measured.get(key) instanceof Number) {
               final double value = measured.getDouble(key);
               extremes.merge(key, new double[] { value, value },
                     (a, b) -> new double[] { Math.min(a[0], b[0]), Math.max(a[1], b[1]) });
            }
         }
         if(measured.has("values")) {
            measured.getJSONArray("values").forEach(value -> allValues.add((Integer) value));
         }
      }
      extremes.forEach((key, extreme) -> {
         if(!NOT_RANGED.contains(key)) {
            ranges.put(key, new double[] { extreme[0] * (1 - BAND), extreme[1] * (1 + BAND) });
         }
      });
      sizes = wholeRange(extremes.get("size")[0], extremes.get("size")[1], BAND);
      if(extremes.containsKey("stakeholders")) {
         stakeholders = wholeRange(extremes.get("stakeholders")[0], extremes.get("stakeholders")[1], BAND);
         values = new JSONArray(allValues);
      }
   }

   /** Whole numbers from (1 - margin) x low to (1 + margin) x high, rounded outward. */
   private static int[] wholeRange(final double low, final double high, final double margin) {
      // The epsilon keeps 0.95 x 80 from rounding down to 75.
      return new int[] { (int) Math.floor(low * (1 - margin) + 1e-9), (int) Math.ceil(high * (1 + margin) - 1e-9) };
   }

   /** Bands around the benchmark's measured properties, which --match draws from and checks. */
   private void match(final File file, final double relativeBand, final double sizeBand) {
      band = relativeBand;
      target = measure(load(file));
      benchmarks.put(file.getName(), target);
      for(final String key : target.keySet()) {
         // SP draws each stakeholder's share instead of their spread.
         if(target.get(key) instanceof Number && !NOT_RANGED.contains(key) && !key.equals("stakeholder_skew")) {
            final double value = target.getDouble(key);
            ranges.put(key, new double[] { value * (1 - band), value * (1 + band) });
         }
      }
      final int size = target.getInt("size");
      sizes = wholeRange(size, size, sizeBand);
      if(target.has("stakeholders")) {
         stakeholders = new int[] { target.getInt("stakeholders"), target.getInt("stakeholders") };
         values = target.getJSONArray("values");
         targetShares = target.getJSONArray("stakeholder_shares");
      }
      System.out.println("Matching " + file + ": " + target);
   }

   /** The ranges, sizes, SP stakeholders and values, and the benchmarks' measured properties. */
   private JSONObject describeRanges() {
      final JSONObject description = new JSONObject();
      description.put("sizes", new JSONArray().put(sizes[0]).put(sizes[1]));
      final JSONObject ranged = new JSONObject();
      ranges.forEach((key, range) -> ranged.put(key, new JSONArray().put(round(range[0])).put(round(range[1]))));
      description.put("ranges", ranged);
      if(stakeholders != null) {
         description.put("stakeholders", new JSONArray().put(stakeholders[0]).put(stakeholders[1]));
         description.put("values", values);
      }
      if(target != null) {
         description.put("band", band);
      }
      description.put("benchmarks", benchmarks);
      return description;
   }

   private static double round(final double value) {
      return Math.round(value * 1e4) / 1e4;
   }

   /** The size and the other properties, measured on a model of the case. */
   private JSONObject measure(final EObject root) {
      final JSONObject properties = new JSONObject();
      switch(caseId) {
         case "cra": {
            int attributes = 0;
            int methods = 0;
            int data = 0;
            int calls = 0;
            for(final Feature feature : ((ClassModel) root).getFeatures()) {
               if(feature instanceof Method) {
                  methods++;
                  data += ((Method) feature).getDataDependency().size();
                  calls += ((Method) feature).getFunctionalDependency().size();
               } else {
                  attributes++;
               }
            }
            final int size = attributes + methods;
            properties.put("size", size);
            properties.put("attribute_share", attributes / (double) size);
            properties.put("data_density", data / (double) (methods * attributes));
            properties.put("call_density", calls / (double) (methods * (methods - 1)));
            break;
         }
         case "slb": {
            final List<Stack> stacks = ((StackModel) root).getStacks();
            double sum = 0;
            for(final Stack stack : stacks) {
               sum += stack.getLoad();
            }
            properties.put("size", stacks.size());
            properties.put("mean_load", sum / stacks.size());
            break;
         }
         default: {
            final Plan plan = (Plan) root;
            final List<WorkItem> items = plan.getBacklog().getWorkitems();
            final JSONArray shares = new JSONArray();
            final double[] logShares = new double[plan.getStakeholders().size()];
            for(int i = 0; i < logShares.length; i++) {
               final Stakeholder stakeholder = plan.getStakeholders().get(i);
               final double share = items.stream().filter(item -> item.getStakeholder() == stakeholder).count()
                     / (double) items.size();
               shares.put(share);
               logShares[i] = Math.log(share);
            }
            final Set<Integer> values = new TreeSet<>();
            for(final WorkItem item : items) {
               values.add(item.getEffort());
               values.add(item.getImportance());
            }
            properties.put("size", items.size());
            properties.put("stakeholders", logShares.length);
            properties.put("stakeholder_shares", shares);
            properties.put("stakeholder_skew", standardDeviation(logShares));
            properties.put("min_sprints_per_item", plan.getMinSprints() / (double) items.size());
            properties.put("max_sprints_per_item", plan.getMaxSprints() / (double) items.size());
            properties.put("values", new JSONArray(values));
         }
      }
      return properties;
   }

   /**
    * With --match: whether each measured property of the model lies within its band. A property that
    * counts whole things per base is checked as the count, against the band around the benchmark's value
    * times this model's base, rounded outward; so is each SP stakeholder's number of items.
    */
   private boolean withinBand(final EObject root) {
      final JSONObject measured = measure(root);
      final Map<String, Double> bases = bases(root);
      final int size = measured.getInt("size");
      for(final Map.Entry<String, double[]> range : ranges.entrySet()) {
         final String key = range.getKey();
         final double value = measured.getDouble(key);
         if(bases.containsKey(key) ? !countWithinBand(value * bases.get(key), target.getDouble(key) * bases.get(key))
               : !(value >= range.getValue()[0] - 1e-9 && value <= range.getValue()[1] + 1e-9)) {
            return false;
         }
      }
      if(targetShares != null) {
         final JSONArray shares = measured.getJSONArray("stakeholder_shares");
         for(int i = 0; i < targetShares.length(); i++) {
            if(!countWithinBand(shares.getDouble(i) * size, targetShares.getDouble(i) * size)) {
               return false;
            }
         }
      }
      return true;
   }

   /** Whether the whole number count lies within the band around exact, rounded outward. */
   private boolean countWithinBand(final double count, final double exact) {
      final int[] allowed = wholeRange(exact, exact, band);
      return Math.round(count) >= allowed[0] && Math.round(count) <= allowed[1];
   }

   /** For each property that counts whole things, what it counts them per on this model: value x base is the count. */
   private Map<String, Double> bases(final EObject root) {
      final Map<String, Double> bases = new HashMap<>();
      switch(caseId) {
         case "cra": {
            double attributes = 0;
            double methods = 0;
            for(final Feature feature : ((ClassModel) root).getFeatures()) {
               if(feature instanceof Method) {
                  methods++;
               } else {
                  attributes++;
               }
            }
            bases.put("attribute_share", attributes + methods);
            bases.put("data_density", methods * attributes);
            bases.put("call_density", methods * (methods - 1));
            break;
         }
         case "slb":
            bases.put("mean_load", (double) ((StackModel) root).getStacks().size());
            break;
         default: {
            final double size = ((Plan) root).getBacklog().getWorkitems().size();
            bases.put("min_sprints_per_item", size);
            bases.put("max_sprints_per_item", size);
         }
      }
      return bases;
   }

   private void generateSplit(final String split, final Path folder, final String folderName, final int count,
         final int minSize, final int maxSize, final boolean stratified) throws IOException {
      if(count == 0) {
         return;
      }
      Files.createDirectories(folder);
      final List<Integer> sizes = sampleSizes(count, minSize, maxSize, stratified);
      for(int i = 0; i < count; i++) {
         final int size = sizes.get(i);
         final String id = String.format("%04d-n%d", i, size);
         final Path path = folder.resolve(id + ".xmi");
         generateNewModel(split, folderName, id, size, path);
      }
   }

   /** Log-uniform sizes; stratified: one draw per equal-width log interval, in random order. */
   private List<Integer> sampleSizes(final int count, final int minSize, final int maxSize, final boolean stratified) {
      final double low = Math.log(minSize);
      final double high = Math.log(maxSize + 1.0);
      final List<Integer> sizes = new ArrayList<>();
      for(int i = 0; i < count; i++) {
         final double draw = stratified ? low + (i + random.nextDouble()) * (high - low) / count
               : low + random.nextDouble() * (high - low);
         sizes.add(Math.min((int) Math.floor(Math.exp(draw)), maxSize));
      }
      if(stratified) {
         Collections.shuffle(sizes, random);
      }
      return sizes;
   }

   private void generateNewModel(final String split, final String folderName, final String id, final int size,
         final Path path) throws IOException {
      final int attempts = target != null ? MAX_MATCHED_ATTEMPTS : MAX_ATTEMPTS;
      for(int attempt = 0; attempt < attempts; attempt++) {
         final long modelSeed = random.nextInt(Integer.MAX_VALUE);
         final JSONObject properties = sampleProperties();
         final EObject root = createModel(size, properties, new Random(modelSeed));
         if(target != null && !withinBand(root)) {
            continue;
         }
         final Resource resource = newResourceSet().createResource(URI.createFileURI(path.toAbsolutePath().toString()));
         resource.getContents().add(root);
         final String hash = canonicalHash(resource);
         if(seen.add(hash)) {
            final Map<String, Object> saveOptions = new HashMap<>();
            saveOptions.put(XMLResource.OPTION_ENCODING, "ASCII");
            resource.save(saveOptions);
            manifest.add(String.join(",", id, split, Integer.toString(size), Long.toString(modelSeed),
                  "\"" + properties.toString().replace("\"", "\"\"") + "\"", hash));
            return;
         }
      }
      throw new IllegalStateException(
            "Could not generate a new " + caseId + " model of size " + size + " in " + attempts + " attempts");
   }

   private double uniform(final double[] range) {
      return range[0] + random.nextDouble() * (range[1] - range[0]);
   }

   /** Each ranged property uniformly; SP also the stakeholder count, their shares with --match, and the values. */
   private JSONObject sampleProperties() {
      final JSONObject properties = new JSONObject();
      ranges.forEach((key, range) -> properties.put(key, uniform(range)));
      if(stakeholders != null) {
         properties.put("stakeholders", stakeholders[0] + random.nextInt(stakeholders[1] - stakeholders[0] + 1));
         if(targetShares != null) {
            final JSONArray drawn = new JSONArray();
            for(int i = 0; i < targetShares.length(); i++) {
               drawn.put(targetShares.getDouble(i) * (1 - band + 2 * band * random.nextDouble()));
            }
            properties.put("stakeholder_shares", drawn);
         }
         properties.put("values", values);
      }
      return properties;
   }

   private EObject createModel(final int size, final JSONObject properties, final Random modelRandom) {
      switch(caseId) {
         case "cra":
            return createCra(size, properties, modelRandom);
         case "slb":
            return createSlb(size, properties, modelRandom);
         default:
            return createSp(size, properties, modelRandom);
      }
   }

   /** Lines per object, sorted: the hash does not depend on element or reference order. */
   private static String canonicalHash(final Resource resource) {
      final List<String> lines = new ArrayList<>();
      final TreeIterator<EObject> contents = resource.getAllContents();
      while(contents.hasNext()) {
         final EObject object = contents.next();
         final StringBuilder line = new StringBuilder(object.eClass().getName());
         for(final EAttribute attribute : object.eClass().getEAllAttributes()) {
            line.append('|').append(attribute.getName()).append('=').append(object.eGet(attribute));
         }
         for(final EReference reference : object.eClass().getEAllReferences()) {
            if(reference.isContainment() || reference.isContainer()) {
               continue;
            }
            final List<String> targets = new ArrayList<>();
            final Object value = object.eGet(reference);
            if(value instanceof List) {
               for(final Object target : (List<?>) value) {
                  targets.add(label((EObject) target));
               }
            } else if(value != null) {
               targets.add(label((EObject) value));
            }
            Collections.sort(targets);
            line.append('|').append(reference.getName()).append('=').append(targets);
         }
         lines.add(line.toString());
      }
      Collections.sort(lines);
      try {
         final MessageDigest digest = MessageDigest.getInstance("SHA-256");
         final byte[] hash = digest.digest(String.join("\n", lines).getBytes(StandardCharsets.UTF_8));
         final StringBuilder hex = new StringBuilder();
         for(final byte b : hash) {
            hex.append(String.format("%02x", b));
         }
         return hex.toString();
      } catch(final NoSuchAlgorithmException e) {
         throw new IllegalStateException(e);
      }
   }

   private static String label(final EObject object) {
      final StringBuilder label = new StringBuilder(object.eClass().getName());
      for(final EAttribute attribute : object.eClass().getEAllAttributes()) {
         label.append(':').append(object.eGet(attribute));
      }
      return label.toString();
   }

   private static ResourceSet newResourceSet() {
      ArchitecturePackage.eINSTANCE.eClass();
      StackPackage.eINSTANCE.eClass();
      SprintPlanningPackage.eINSTANCE.eClass();
      final ResourceSet resourceSet = new ResourceSetImpl();
      resourceSet.getResourceFactoryRegistry().getExtensionToFactoryMap().put("xmi", new XMIResourceFactoryImpl());
      return resourceSet;
   }

   /** Each method uses each attribute with probability data_density, and calls each other method with probability call_density. */
   private static EObject createCra(final int size, final JSONObject properties, final Random random) {
      final double attributeShare = properties.getDouble("attribute_share");
      final double dataDensity = properties.getDouble("data_density");
      final double callDensity = properties.getDouble("call_density");
      final ArchitectureFactory factory = ArchitectureFactory.eINSTANCE;
      final ClassModel model = factory.createClassModel();

      // At least one of each, placed at random positions in the feature list.
      final int attributes = Math.max(1, Math.min(size - 1, (int) Math.round(size * attributeShare)));
      final List<Boolean> isAttribute = new ArrayList<>();
      for(int i = 0; i < size; i++) {
         isAttribute.add(i < attributes);
      }
      Collections.shuffle(isAttribute, random);

      final List<Method> methods = new ArrayList<>();
      final List<Attribute> attributeList = new ArrayList<>();
      for(int i = 0; i < size; i++) {
         final Feature feature;
         if(isAttribute.get(i)) {
            final Attribute attribute = factory.createAttribute();
            attributeList.add(attribute);
            feature = attribute;
            feature.setName("A_" + i);
         } else {
            final Method method = factory.createMethod();
            methods.add(method);
            feature = method;
            feature.setName("M_" + i);
         }
         model.getFeatures().add(feature);
      }

      for(final Method method : methods) {
         for(final Attribute attribute : attributeList) {
            if(random.nextDouble() < dataDensity) {
               method.getDataDependency().add(attribute);
            }
         }
         for(final Method other : methods) {
            if(other != method && random.nextDouble() < callDensity) {
               method.getFunctionalDependency().add(other);
            }
         }
      }
      return model;
   }

   /**
    * Stacks in a ring, with loads drawn uniformly around mean_load, from max(0, 2 x mean_load - SLB_MAX_LOAD)
    * to min(SLB_MAX_LOAD, 2 x mean_load), rounded.
    */
   private static EObject createSlb(final int size, final JSONObject properties, final Random random) {
      final double meanLoad = properties.getDouble("mean_load");
      final double low = Math.max(0, 2 * meanLoad - SLB_MAX_LOAD);
      final double high = Math.min(SLB_MAX_LOAD, 2 * meanLoad);

      final StackFactory factory = StackFactory.eINSTANCE;
      final StackModel model = factory.createStackModel();
      final List<Stack> stacks = new ArrayList<>();
      for(int i = 0; i < size; i++) {
         final Stack stack = factory.createStack();
         stack.setId("Stack_" + i);
         stack.setLoad((int) Math.round(low + random.nextDouble() * (high - low)));
         stacks.add(stack);
         model.getStacks().add(stack);
      }
      for(int i = 0; i < size; i++) {
         stacks.get(i).setRight(stacks.get((i + 1) % size));
         stacks.get(i).setLeft(stacks.get(Math.floorMod(i - 1, size)));
      }
      return model;
   }

   /**
    * Work items with Effort and Importance drawn uniformly from values; the sprint bounds are the drawn
    * sprints per item times the size (at least 1, and the maximum above the minimum). Each stakeholder
    * gets its weight's share of the items (largest remainder, at least one), in random order: the drawn
    * stakeholder_shares, or log-normal weights whose logs have standard deviation stakeholder_skew.
    */
   private static EObject createSp(final int size, final JSONObject properties, final Random random) {
      final int numStakeholders = properties.getInt("stakeholders");
      final JSONArray shares = properties.optJSONArray("stakeholder_shares");
      final JSONArray values = properties.getJSONArray("values");

      final SprintPlanningFactory factory = SprintPlanningFactory.eINSTANCE;
      final Plan plan = factory.createPlan();
      final int minSprints = Math.max(1, (int) Math.round(properties.getDouble("min_sprints_per_item") * size));
      plan.setMinSprints(minSprints);
      plan.setMaxSprints(
            Math.max(minSprints + 1, (int) Math.round(properties.getDouble("max_sprints_per_item") * size)));

      final double[] weights = new double[numStakeholders];
      if(shares != null) {
         for(int i = 0; i < numStakeholders; i++) {
            weights[i] = shares.getDouble(i);
         }
      } else {
         final double[] logs = new double[numStakeholders];
         for(int i = 0; i < numStakeholders; i++) {
            logs[i] = random.nextGaussian();
         }
         final double mean = Arrays.stream(logs).average().orElse(0);
         final double deviation = standardDeviation(logs);
         for(int i = 0; i < numStakeholders; i++) {
            weights[i] = Math.exp(properties.getDouble("stakeholder_skew") * (logs[i] - mean) / deviation);
         }
      }
      for(int i = 0; i < numStakeholders; i++) {
         plan.getStakeholders().add(factory.createStakeholder());
      }

      final List<Integer> owners = exactOwners(weights, size, random);
      final Backlog backlog = factory.createBacklog();
      plan.setBacklog(backlog);
      for(int i = 0; i < size; i++) {
         final WorkItem item = factory.createWorkItem();
         item.setName("W" + i);
         item.setEffort(values.getInt(random.nextInt(values.length())));
         item.setImportance(values.getInt(random.nextInt(values.length())));
         backlog.getWorkitems().add(item);
         item.setStakeholder(plan.getStakeholders().get(owners.get(i)));
      }
      return plan;
   }

   /** Population standard deviation. */
   private static double standardDeviation(final double[] xs) {
      final double mean = Arrays.stream(xs).average().orElse(0);
      return Math.sqrt(Arrays.stream(xs).map(x -> (x - mean) * (x - mean)).average().orElse(0));
   }

   /** Stakeholder indices, one per item: each weight's share of size items (largest remainder, at least 1), shuffled. */
   private static List<Integer> exactOwners(final double[] weights, final int size, final Random random) {
      final double total = Arrays.stream(weights).sum();
      final int[] counts = new int[weights.length];
      final double[] remainders = new double[weights.length];
      int assigned = 0;
      for(int i = 0; i < weights.length; i++) {
         final double exact = weights[i] / total * size;
         counts[i] = Math.max(1, (int) Math.floor(exact));
         remainders[i] = exact - Math.floor(exact);
         assigned += counts[i];
      }
      final Integer[] order = new Integer[weights.length];
      for(int i = 0; i < order.length; i++) {
         order[i] = i;
      }
      Arrays.sort(order, (a, b) -> Double.compare(remainders[b], remainders[a]));
      for(int k = 0; assigned < size; k = (k + 1) % order.length) {
         counts[order[k]]++;
         assigned++;
      }
      for(int k = order.length - 1; assigned > size; k = (k + order.length - 1) % order.length) {
         if(counts[order[k]] > 1) {
            counts[order[k]]--;
            assigned--;
         }
      }
      final List<Integer> owners = new ArrayList<>();
      for(int i = 0; i < counts.length; i++) {
         for(int c = 0; c < counts[i]; c++) {
            owners.add(i);
         }
      }
      Collections.shuffle(owners, random);
      return owners;
   }
}
