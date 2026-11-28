import images from '../preset-images.json'
import { imagePart, type Item } from './request'

interface Preset {
  name: string
  note: string
  items: Item[]
  vision?: boolean
}
const search = [
  'Can I bring a bike on the train?',
  'Bicycles need a reservation on intercity trains.',
  'Seat upgrades are available until departure.',
  'The last ferry leaves at 8 pm.',
]
export const presets: Preset[] = [
  {
    name: 'Semantic search',
    note: 'Use the first item as the query and rank the passages.',
    items: search,
  },
  {
    name: 'Duplicate tickets',
    note: 'Which ticket describes the same problem as the first?',
    items: [
      'The reset link says it expired as soon as I open it.',
      'My password reset email arrives with a link that is already invalid.',
      'The invoice has the wrong billing address.',
      'I never received the confirmation email.',
    ],
  },
  {
    name: 'Multilingual matching',
    note: 'Compare the delivery questions across languages.',
    items: [
      'When will my order arrive?',
      '¿Cuándo llega mi pedido?',
      'Où puis-je modifier mon adresse ?',
      'Wann wird meine Bestellung geliefert?',
    ],
  },
  {
    name: 'Image and caption',
    vision: true,
    note: 'Pick an image as the query and compare the captions.',
    items: [
      { content: [imagePart(images.bicycleSign)] },
      { content: [imagePart(images.trainSign)] },
      'A bicycle sign marks the cycle route.',
      'A train sign marks the railway station.',
    ],
  },
  {
    name: 'Matryoshka comparison',
    note: 'Run at full size, then select a smaller size and run again. Compare ranks to see which matches stay near the top.',
    items: search,
  },
  {
    name: 'Topic clusters',
    note: 'Look for groups of similar items in the matrix.',
    items: [
      'The espresso grind is too coarse.',
      'Use a finer grind for a slower espresso shot.',
      'Fresh beans improve the taste of coffee.',
      'The rear tire keeps losing pressure.',
      'Inspect the inner tube for a puncture.',
      'Inflate both tires before the ride.',
    ],
  },
]
